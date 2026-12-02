# InferX classification-v2 dataset

Codex authored all records for CX-003 on 2026-12-03 (Asia/Calcutta project date). Prompts and conversation snippets are fictional and distributed under MIT with the repository. The dataset has 96 development and training records (12 per outcome) and 64 locked evaluation records (8 per outcome). The holdout was authored separately after the heuristic and learning configuration were frozen and the training artifact had been generated. Both sets came from the same authoring model in one session. There is no independent human annotation or external corpus.

## Taxonomy

| Outcome | Labeling rule |
| --- | --- |
| coding | The main requested deliverable concerns software implementation, debugging or tooling. |
| finance | The main request concerns financial decisions, accounts, markets, liabilities or cash flows. |
| data_analysis | The request aggregates, transforms or interprets records or measurements. |
| research | The request evaluates sources, evidence or a study design. |
| mathematics | The primary task is abstract calculation or mathematical reasoning. |
| general_assistance | The request asks for everyday advice, planning or writing. |
| ambiguous | An unresolved reference or multiple credible domains make the route unclear. |
| ood | The request requires a capability outside text assistance here, or is an event/status message without a supported task. |

Candidate domains, intent and complexity are outside the gold label scope. Domain labels follow the requested deliverable, even if the prompt mentions another domain. Keep this taxonomy fixed for future architecture or precision comparisons. Introduce a new dataset version for label policy changes or adjudication.

## Boundaries and leakage controls

Each JSONL row includes a unique ID, scenario group, label, message and optional recent context. A group identifies a scenario and must remain in one split. Holdout prompts were composed by scenario with no paraphrasing or generation templates taken from training. They include short and long requests, mixed-domain deliverables, incidental keywords, domain overlap, missing referents and changes in subject. Multiple context turns, when present, belong to the same row and group.

The loader validates schema, class balance and IDs. The evaluator rejects shared groups, normalized duplicates and cross-split strings with character sequence similarity of at least 0.84 for messages of 16 or more characters. These checks cannot detect all semantic paraphrases. Training reads only `train.jsonl`. Models predict from the message only, so labels, IDs, group names, split ordering and context fields cannot supply features. The legacy CX-002 frozen set did not enter development, training or scoring in CX-003.

Synthetic writing and the narrow range of simulated status messages can still create text shortcuts, especially for OOD. The balanced class counts do not reflect deployment prevalence. An external, independently labeled workload remains necessary for production claims. Treat inspected holdout outcomes as a historical benchmark. Future design informed by them needs a separate final holdout.
