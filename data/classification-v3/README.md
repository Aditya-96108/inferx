# Classification-v3 and human review

Rebuild with `uv run --locked python -m experiments.dataset_v3 --download`. The command uses a small pinned cache under `data/raw/cx003b/` and writes train, validation, test, manifest and review CSV to `data/processed/classification-v3/`. All mixed-source rows remain local. See [dataset terms and mappings](../../docs/research/DATASET_SELECTION.md).

## Review instructions

1. Open the generated `review.csv` in a spreadsheet or text editor. It contains 128 rows, including all 48 original challenge cases, selected across outcomes. Review the message with the supplied recent turns.
2. Fill `confirmed_label` using the same six domains plus `ambiguous` or `ood`. Leave it empty when you have not reviewed a row. Enter any alternate valid labels in `multiple_domains`, and mark `ambiguous`, `out_of_domain` or `unnatural` as appropriate. Use notes to explain disagreements.
3. Treat a request as ambiguous when multiple readings remain possible with the supplied context. Use OOD when the requested capability is outside the defined text-assistance scope. Do not penalize missing information as if it were present.
4. Save a new, local reviewed copy. Do not modify the frozen dataset or overwrite this benchmark's labels. Use adjudicated labels in a new dataset version. No participant review has occurred yet.

The existing domain taxonomy is preserved. Original Codex-written challenges are in `review-challenges.jsonl`. The pipeline uses same-label deduplication and links known groups, numeric templates and near duplicates before assigning data. It stratifies by source and outcome where the groups permit, caps single-source counts and keeps the original authoring seed reproducible. It does not prove semantic paraphrase disjointness or remove source-specific shortcuts. The mixed-source benchmark and challenge subset are therefore reported separately.
