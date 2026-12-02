# CX-003B statistical classifier benchmark

Measured on 557 held-out classification-v3 examples. All arms saw the same examples in the same order. Statistical arms consumed the current message and up to two recent turns. Historical rules received the same API payload and inspected the current message as designed. Context-dependent challenges only expect a decision supported by the supplied text. The [dataset manifest](classification-v3-dataset-manifest.json) records splits and hashes. These results are separate from CX-003 and should not be compared directly across datasets.

| Arm | Clear domain accuracy | Macro F1 | Coverage | Accuracy accepted | 48-case challenge macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority (finance) | 40.33% | 0.0651 | 100.00% | 35.19% | 0.0278 |
| rules-v1 | 13.99% | 0.2503 | 13.46% | 90.67% | 0.1215 |
| heuristic-v2 | 16.46% | 0.3258 | 16.70% | 86.02% | 0.1628 |
| Multinomial NB | 88.27% | 0.5012 | 93.72% | 82.18% | 0.2831 |
| Word TF-IDF LR | 85.39% | 0.6218 | 94.08% | 79.20% | 0.4152 |
| Character TF-IDF LR | 89.51% | 0.5469 | 94.79% | 82.39% | 0.3690 |
| Word + character TF-IDF LR | 88.68% | 0.5459 | 94.79% | 81.63% | 0.3323 |
| statistical-v3 serving policy (NB) | 88.27% | 0.5033 | 93.54% | 82.34% | 0.2831 |

NB used word unigram/bigram counts and alpha in {0.25, 1}. LR used word (1–2), character (3–5) or both TF-IDF blocks, class-balanced loss, C in {1, 4}, max iterations 500, seed 109 and a single BLAS thread. Each arm's winner was chosen on validation macro F1. NB narrowly won validation (0.5149 versus character LR's 0.5145). Word LR led the test, but did not replace the validation-selected opt-in model. SVM calibration was deferred. An additional classifier would have competed on a validation set with only two examples each of research, data analysis and ambiguity.

## Profiling

Training time is one selected pipeline fit, including fitting the vectorizer. Peak memory is measured Python allocations during a separate fit using tracemalloc. It excludes untracked native allocations and is not process RSS. Artifact size is the portable JSON export. Cold is the first prediction on an already fitted object, with JSON load measured separately. Warm latency covers preprocessing and one-row prediction on the first 100 held-out examples. Batch throughput includes preprocessing on the full test. No HTTP, model provider, agent or tool was timed.

| Arm | Fit (s) | Peak Python (MB) | JSON (MB) | Cold predict (ms) | Warm mean / median / p95 (ms) | Batch rows/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority | — | — | — | 0.003 | 0.0002 / 0.0002 / 0.0002 | 1,006,687 |
| rules-v1 | — | — | — | 0.073 | 0.050 / 0.031 / 0.121 | 25,063 |
| heuristic-v2 | — | — | — | 0.054 | 0.060 / 0.037 / 0.148 | 17,339 |
| NB | 0.104 | 6.82 | 1.31 | 0.638 | 0.337 / 0.321 / 0.404 | 38,254 |
| Word LR | 0.301 | 23.96 | 1.61 | 0.825 | 0.531 / 0.512 / 0.689 | 43,200 |
| Character LR | 1.082 | 50.99 | 3.11 | 1.190 | 0.591 / 0.485 / 0.936 | 11,167 |
| Combined LR | 1.278 | 74.26 | 4.76 | 1.697 | 1.260 / 1.159 / 1.987 | 7,549 |
| statistical-v3 serving | shared NB | shared NB | 1.31 | 0.209 | 0.113 / 0.083 / 0.264 | 13,851 |

NB artifact load took 24.25 ms. Threshold selection and Python allocation measurements use separate steps and are excluded from fit time. The timings are a single-host reference rather than an SLA.

## Confidence, ambiguity and OOD

Temperature 3.0 lowered NB test ECE from 0.1237 to 0.0404 on supported feature vectors. ECE uses ten equal-width top-confidence bins. This aggregate can hide failures on rare classes or other sources. Probability, margin and entropy sweeps and heuristic-guard variants are recorded in the [machine-readable summary](classification-v3-summary.json).

The predefined rule chose maximum validation coverage subject to at least 85% accepted accuracy and 30% coverage, so the experimental choice was a probability threshold of 0.00 without the guard. Validation achieved 95.61% coverage at 88.02% accepted accuracy, but test fell below the validation target at 82.34%. This threshold is unsuitable as a production recommendation. The validation curve shows what a stricter experimental operating point would trade away, without changing the shipped artifact after viewing the test.

| NB probability threshold | Validation coverage / accuracy accepted | Test coverage / accuracy accepted |
| --- | ---: | ---: |
| 0.00 selected | 95.61% / 88.02% | 93.54% / 82.34% |
| 0.70 diagnostic | 82.63% / 96.54% | 75.22% / 93.32% |
| 0.90 diagnostic | 70.99% / 99.46% | 65.35% / 96.70% |

At threshold 0, adding the heuristic guard increased validation accepted accuracy by 0.26 percentage points while reducing coverage by 1.15 points. On test, accuracy rose by 0.11 points while coverage fell by 1.44 points. Its impact was modest. NB detected **27/63 OOD** cases (77.14% precision) and **0/8 ambiguous** cases. Word LR detected 25/63 OOD (83.33% precision) and 2/8 ambiguous (66.67% precision). For eight-outcome compatibility, the selected-policy macro F1 maps one no-feature abstention to the unknown/OOD evaluation bucket. The actual API reports it separately and the OOD detector figures exclude it.

![Naive Bayes risk-coverage curves](classification-v3-risk-coverage.svg)

### Representative failures

- The NB arm treated a financial settlement script change as finance instead of coding.
- An ambiguous follow-up with a budget and a plotted series in context was predicted as mathematics.
- A device heartbeat that mentioned a payment terminal was predicted as finance.
- All six analysis challenge examples received another label. Source-associated language and eight training examples per rare outcome leave major gaps.

The corpus measures mostly English public benchmark phrasing, with high source-label concentration. The 48 separately written, balanced challenges and the pending human review expose limits but do not establish generalization. Raw local predictions and all fitted model manifests are generated under `artifacts/classification-v3/`. Public outputs contain aggregate metrics, hashes and provenance.
