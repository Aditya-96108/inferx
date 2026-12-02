# CX-003 paired classification benchmark

Measured on the same 64 synthetic holdout requests for all three classifiers. The holdout contains 48 single-domain and 16 ambiguous or out-of-domain requests. Each arm had one warmup and 30 timed calls per input on Windows AMD64 with Python 3.12.12. The harness shuffled arm order per request with seed 73. Median and p95 cover the classifier call, including normalization and result construction. They exclude HTTP, routing and provider execution.

| Classifier | Clear domain accuracy | Macro F1 | Abstention | Accuracy among accepted | Median / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `rules-v1` | 25.00% (12/48) | 0.3427 | 78.13% (50/64) | 85.71% (12/14) | 0.0282 / 0.0385 |
| `heuristic-v2` | 37.50% (18/48) | 0.4866 | 70.31% (45/64) | 94.74% (18/19) | 0.0408 / 0.0556 |
| `tfidf-logreg-v1` | 52.08% (25/48) | 0.5295 | 35.94% (23/64) | 60.98% (25/41) | 0.0354 / 0.0499 |

Macro F1 covers six domains plus ambiguity and OOD. Abstentions count as misses on clear-domain tasks. Accepted cases include requests erroneously accepted from the other two classes. Scikit-learn training and export parity verification took 0.061 seconds on the first run and 0.026 seconds on retraining. The generated artifact has 1,101 features and occupies 215,869 bytes. Both runs produced the same SHA-256.

TF-IDF recognized six of eight ambiguous requests with 30% precision. It identified only three of eight OOD requests, versus eight of eight for the heuristic; the heuristic had 18.6% OOD precision because it also rejected many supported requests. TF-IDF's broader acceptance yielded seven more correct clear-domain predictions than the expanded rules, alongside more errors among accepted requests. Its coding recall was one of eight, versus four of eight for the expanded rules. These tradeoffs support retaining the current default while better evaluation data is gathered.

The CX-002 clear-domain score of 9.26% applies to a different split. It cannot be compared directly with the numbers in this table. The CX-003 result measures a small synthetic workload. Scores do not establish safety, calibration, costs or accuracy in production. Further design changes inspired by this report require a new confirmatory holdout.

[Raw per-example predictions, metrics and run manifest](classification-v2-results.json) · [Dataset documentation](../../data/classification-v2/README.md) · [Model card](../architecture/CLASSIFIER_MODEL_CARD.md)
