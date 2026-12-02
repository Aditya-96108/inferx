# InferX baseline dataset v1

All 156 examples were authored synthetically by Codex for CX-002 on 2026-12-03. Input text and contextual turns are fictional. The dataset is distributed with the repository under MIT. It uses no customer data, public benchmark corpus or external labels.

| Split | Coding | Finance | Data analysis | Research | Mathematics | General assistance | Ambiguous | Out of domain | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev | 9 | 9 | 9 | 9 | 9 | 9 | 12 | 12 | 78 |
| Frozen | 9 | 9 | 9 | 9 | 9 | 9 | 12 | 12 | 78 |

Label each example by the routing domain implied by the task. Coding covers software tasks. Finance covers financial reasoning and comparisons. Data analysis covers tabular transformations and interpretation. Research covers methods, sources and synthesis. Mathematics covers abstract calculations and proofs. General assistance covers everyday writing and planning. Ambiguous covers competing domains with no clear single route and unresolved references, including turns after a topic switch. OOD covers inputs outside task-based text assistance and incidental triggers in metadata. Intent, complexity, retrieval, and individual candidate domains are outside the gold label scope.

Each JSONL row records an ID, leakage group, message, label and optional chronological recent context. Each example contains its own conversation where applicable. Examples are independently authored without paraphrase families. Keep any future variants and related turns in the same group and split. The harness rejects repeated IDs, normalized duplicate messages and groups shared across splits. Preserve the v1 files and hashes for comparisons. The fixed split uses no random seed. Use only dev to refine the rules. This small curated dataset is a development and regression resource and cannot establish production generalization.
