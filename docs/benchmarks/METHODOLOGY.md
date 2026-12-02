# Benchmark methodology

**Status:** protocol proposal. No experiments, baselines or savings have been run. Treat all expected improvements as hypotheses.

## Research objective

Determine whether an integrated InferX policy reduces **cost per successful task** and/or end-to-end latency while preserving a preregistered quality floor against simple, credible baselines. Measure decision quality and full workflow overhead separately.

## Experiment matrix

| Study | Arms | Primary question |
|---|---|---|
| Classifier | Rules; TF-IDF + Logistic Regression; fine-tuned DistilBERT/light encoder; optional Jev adapter | Does semantic signal improve held-out classification enough to justify compute/latency? |
| Training method | Full fine-tuning vs PEFT (e.g. LoRA), only for a selected transformer and a stack supporting a fair comparison | Quality, training duration, peak memory, artifact size and inference trade-off |
| Classifier precision | FP32 vs INT8; same artifact/labels and equivalent runtime where feasible | Does quantization preserve calibration/F1 and reduce memory/latency? |
| Context | Full history; truncation; summary; retrieval; topic-aware selection | Does selected context reduce tokens without losing needed facts or task success? |
| Routing | Static model; explicit rules; learned/adaptive policy | Quality-cost-latency frontier after classifier and fallback overhead |
| Context switching | No memory; naive latest-topic; topic graph with candidate/abstain behavior | Continuation, new topic, restore, ambiguity and cross-topic link accuracy |
| Quality cascade | Single model; cheap-first with selective verifier/escalation; strong-only | Marginal quality gain and cost of verifier/escalation including failure paths |
| System ablation | Full system and remove one component at a time (classifier, context selection, adaptive router, orchestration, verifier) | Which modules add measurable value versus overhead? |

## Baselines and controls

- **Static baseline:** strongest feasible single model for the workload, pinned for all tasks.
- **Rules baseline:** explicit task/constraint rules with deterministic defaults.
- **Router baseline:** one selected external/open router configured and version-pinned, or a clearly described static policy if unavailable.
- **Context baseline:** send the full available, authorized conversation history under the same provider token budget.
- **Quality baseline:** same prompts and model/version as the relevant system arm, without optional InferX stages.
- Use the same examples, label definitions, provider/model versions, generation settings, tool permissions, timeouts and budget caps across paired arms. Record provider drift or rerun dates.
- Randomize arm order when live services may drift. Cache policy must be the same or explicitly reported. Keep retries, failures and timeouts in denominators.
- Separate classifier-only latency from complete request latency; include policy, memory retrieval/summarization, instrumentation, retries, tools and verification in end-to-end totals.
- Run a local/mock track for deterministic tests and a clearly labeled live-provider track for realistic cost/latency. Do not mix simulated prices or outputs with measured API data.

## Data, splits and leakage prevention

1. Define tasks and labels before model tuning. Capture source, license/terms, date, hash/version, labelers and adjudication notes for every dataset.
2. Deduplicate exact and near-duplicate examples before split. Group by conversation, user/template/source/task family so related turns cannot cross train/validation/test boundaries.
3. Use a fixed, recorded seed and publish split IDs or hashes where redistribution is permitted.
4. Fit vocabulary, feature selection, normalization and training only on train. Fit calibration, thresholds and routing policy on validation. Open test once for final evaluation; do not revise labels/hyperparameters from it without creating a new holdout.
5. Preserve separate distribution-shift and adversarial sets; do not tune on them. Remove secrets and personal data; document filtering.
6. For dialogue context, split at the conversation/group level and include long-session, multiple-topic, ambiguous-reference, restored-topic and dependency-crossing cases.
7. If using benchmark datasets, verify current license, intended use, contamination and benchmark validity. Record citations and any derived-data restrictions.

## Metrics

### Classification and switching

- Accuracy and **macro F1**; per-class precision/recall/F1 and confusion matrix.
- Calibration: negative log likelihood, Brier score, expected calibration error (with binning method), risk-coverage and abstention rate.
- Context-switching accuracy for continue/new/restore/cross-topic/ambiguous; wrong-topic restore rate; clarification rate; cross-topic dependency recall.
- Route regret against oracle and constrained alternatives, explicitly using held-out quality and provider cost estimates.
- Training duration, peak host/GPU memory, model/artifact size, inference memory, batch-1 classification latency (p50/p95) and throughput at defined concurrency.

### Context, runtime and quality

- Input/output/total tokens, context selection precision/recall on annotated required facts, and compression ratio.
- End-to-end p50/p95 latency, throughput, timeout/failure rate and retries, with concurrency and hardware stated.
- Provider charges using dated actual usage/prices when available; estimates labeled with source/date/assumptions.
- Task success rate and rubric-based quality, blind-scored where feasible. Report inter-rater agreement and judge model/version if automated.
- **Cost per successful task** = total attributable system cost / number of tasks meeting the preregistered success criterion. Include unsuccessful calls and all overhead. Also report cost per request so denominator effects are visible.
- Quality-aware cascade escalation/verification rate, false pass/fail, verifier agreement with adjudicated outcomes, and marginal cost/latency per corrected failure.

### Statistical reporting

Use paired comparisons on identical items. Report sample count, effect size and bootstrap confidence intervals (resampling by conversation/task group). For model/provider stochasticity, repeat runs or report seeds. Predeclare quality non-inferiority margin and decision thresholds; no margin or threshold is selected yet. Report all arms, including regressions and failed runs.

## Required run manifest

Each run records: run ID/time; repository revision; command; configuration; dataset provenance/hash/split; seed; labels; classifier/weights/tokenizer revision; library versions; hardware/OS; provider/model and dated price source; prompt/template revision; generation settings; batch/concurrency; cache and retry policy; raw outputs or privacy-safe reference; metrics; exclusions; failures; reviewer and limitations.

## Acceptance gates (initial targets to agree before implementation)

Do not set numeric performance targets until a representative workload and quality rubric are known. Before each study, specify sample size, quality floor/non-inferiority margin, budget, latency SLO, relevant confidence intervals and acceptable failure rate. Shipping a learned policy requires a clear improvement over the simpler baseline on the intended workload, with all added overhead included and a safe override/fallback.

## Experiment execution sequence

1. Validate dataset provenance, label quality, workload realism and static baseline.
2. Measure rules and direct/static execution first.
3. Add TF-IDF/linear classifier and calibration; compare quality-cost-latency curves.
4. Evaluate context selection independently with required-fact recall and task success.
5. Add adaptive routing, then selective verification; attribute marginal gains and overhead.
6. Evaluate context switching, full system and ablations.
7. Only then consider transformer fine-tuning, PEFT and quantization under actual hardware limits.
8. Publish reproducible commands, aggregate results, raw-data limitations and machine-readable manifests.
